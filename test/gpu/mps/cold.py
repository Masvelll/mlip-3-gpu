#!/usr/bin/env python3
"""Time a complete MD batch or a single trajectory, including startup."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import signal
import sys

from campaign import CARBON_CASES, CASES, check_end, digest, inputs, lammps
from replicas import run_batch, stop


def paired(modes, device_list=False):
    """Keep process counts and kernels paired even when the order is reversed."""
    return [(label, n, v) for name, n, v in modes
            for label in (name, name + (".alt.f1.d1" if device_list else ".alt.f1"))]


def layout(mode, jobs, trajectory, ranks):
    base = mode.split(".")[0]
    if trajectory:
        return base.startswith("p"), 1 if base == "ne1" else ranks
    return jobs > 1 and not base.startswith("plain"), 1


def nve_deck(case, precision, steps, dt, period, skin=None):
    """Keep the one-rank initialization identical across binaries and seeds."""
    script, _ = lammps(case, precision, steps, 0, verify=True, skin=skin, timestep_fs=dt)
    if "fix integrate all nve" not in script or "velocity all create 600 4928459 " not in script:
        raise ValueError("Expected the standard NVE initialization")
    if case.startswith("al"):
        script = script.replace(f"read_data ../../{case}-cpu/0/full.data", inputs(case, False)[3])
    script = script.replace("thermo 1000000", f"thermo {period}")
    script = script.replace("create 600 4928459 ", "create 600 ${seed} ")
    return script[:script.index("\nrun ")] + f"\nrun {steps}\n" + script[script.index("write_dump "):]


def carbon_deck(case, precision, steps, dt, skin=None, verify=False):
    script, _ = lammps(case, precision, steps, 0, skin=skin, timestep_fs=dt, verify=verify)
    head = script[:script.index("\nrun ") + 1].replace("create 3000 20261112 ", "create 3000 ${seed} ")
    tail = script[script.index("write_dump "):] if verify else 'print "MD_COMPLETE"\n'
    return head + f"run {steps}\n" + tail


def energy_trace(text, atoms, steps, dt, period):
    """Total energy in eV per atom. Fit drift against physical time in ps."""
    data = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 11 or not parts[0].isdigit():
            continue
        step, n = map(int, parts[:2])
        temp, pe, total = map(float, parts[2:5])
        if n != atoms or not all(map(math.isfinite, (temp, pe, total))):
            raise ValueError("Bad NVE sample")
        data.append((step, total/atoms))
    expected = list(range(0, steps, period)) + [steps]
    if [r[0] for r in data] != expected or len(data) < 3:
        raise ValueError("Incomplete NVE trace")
    times = [k*dt/1000 for k, _ in data]
    energy = [e for _, e in data]
    t0 = math.fsum(times)/len(times)
    e0 = math.fsum(energy)/len(energy)
    slope = math.fsum((t-t0)*(e-e0) for t,e in zip(times, energy))/math.fsum((t-t0)**2 for t in times)
    return dict(samples=len(data), duration_ps=times[-1], initial_eV_atom=energy[0],
                range_eV_atom=max(energy)-min(energy), delta_eV_atom=energy[-1]-energy[0],
                slope_eV_atom_ps=slope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--candidate", type=Path,
                        help="Pair original settings with MLIP_GPU_INFER_FAST=1 on this binary")
    parser.add_argument("--device-list", action="store_true",
                        help="Also enable the experimental neighbor list on the candidate")
    parser.add_argument("--one-rank", action="store_true", help="Only the one-rank --trajectory comparison")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--timestep-fs", type=float, default=1., help="MD timestep in fs")
    parser.add_argument("--skin", type=float, help="Neighbor skin in Angstroms")
    parser.add_argument("--candidate-skin", type=float, help="Override --skin for the candidate trajectory")
    parser.add_argument("--verify-end", action="store_true", help="Save and check each final carbon frame")
    parser.add_argument("--telemetry", action="store_true", help="Sample one dedicated GPU using NVML")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--variant", help="Fixed variant (shared8tf for fp32, shared8 for fp64)")
    parser.add_argument("--nve-case", choices=("al500", "al16", "quartz24", "si24", "si26", "tav28"),
                        help="Measure energy drift and verify each final frame on CPU")
    parser.add_argument("--count", type=int, choices=(1, 2, 4, 8), default=4, help="NVE seed count")
    parser.add_argument("--sample-every", type=int, default=20, help="NVE sampling period in steps")
    parser.add_argument("--cells", type=int, help="Replicate an NVE Si, quartz or TaVCrW cell per axis")
    parser.add_argument("--trajectory", choices=sorted(CARBON_CASES),
                        help="Measure a single trajectory with one process and with MPI +/- MPS")
    parser.add_argument("--ranks", type=int, default=8, choices=(2, 4, 8, 16))
    parser.add_argument("--controls", action="store_true",
                        help="Fix the kernel and include two clients and eight without MPS")
    args = parser.parse_args()
    if args.device_list and not args.candidate:
        parser.error("--device-list requires a candidate binary")
    if args.candidate_skin is not None and (not args.candidate or not args.trajectory or
                                            not math.isfinite(args.candidate_skin) or args.candidate_skin <= 0):
        parser.error("--candidate-skin needs a paired trajectory and a positive skin")
    if args.verify_end and args.nve_case:
        parser.error("--nve-case already checks each final frame")
    if args.one_rank and not args.trajectory:
        parser.error("--one-rank requires --trajectory")
    if args.telemetry:
        from telemetry import observe
    if args.repeats < 1 or args.steps < 1:
        parser.error("Use positive repeat and step counts")
    if args.skin is not None and (not math.isfinite(args.skin) or args.skin <= 0):
        parser.error("Use a positive finite neighbor skin")
    if args.controls and args.trajectory:
        parser.error("--controls is for independent trajectories")
    if args.nve_case:
        if args.trajectory or args.controls or args.variant:
            parser.error("Use --nve-case alone for the automatic kernels")
        if args.sample_every <= 0 or args.sample_every >= args.steps:
            parser.error("Use a positive sampling period shorter than the NVE run")
    if args.cells is not None:
        if args.cells <= 0 or not args.nve_case or args.nve_case.startswith("al"):
            parser.error("--cells requires positive replication for Si, quartz or TaVCrW")
        CASES[args.nve_case] = (args.cells, CASES[args.nve_case][1])
    if not args.variant and not args.trajectory and not args.nve_case:
        args.variant = "shared8tf" if args.precision == "fp32" else "shared8"
    if args.variant and args.variant.endswith("f") != (args.precision == "fp32"):
        parser.error("Use a kernel variant of the requested precision")
    case = args.nve_case or args.trajectory or "c990"
    model, data, n, _ = inputs(case, False)
    seeds = list(range(20261112, 20261120))
    modes = [("serial", 1, None), ("auto8", 8, None), ("fixed4", 4, args.variant),
             ("fixed8", 8, args.variant), ("fixed1", 1, args.variant)]
    if args.nve_case:
        seeds = list(range(4928459, 4928459 + args.count))
        modes = [("serial", 1, None)]
        if args.count > 1:
            modes.extend([(f"plain{args.count}", args.count, None), (f"auto{args.count}", args.count, None)])
    elif args.trajectory:
        seeds = seeds[:1]
        modes = [(m, 1, args.variant) for m in ("ne1", f"np{args.ranks}", f"p{args.ranks}")]
        if args.one_rank:
            modes = modes[:1]
    elif args.controls:
        modes = [(f"fixed{n}", n, args.variant) for n in (1, 2, 4, 8)]
        modes.append(("plain8", 8, args.variant))
    elif args.candidate:
        modes = [(f"fixed{n}", n, args.variant) for n in (1, 4, 8)]
    if args.candidate:
        modes = paired(modes, args.device_list)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLIP_")}
    env["MLIP_GPU_LIST_REUSE"] = "1"
    env["MLIP_GPU_INFER_FAST"] = "0"     # original kernels unless the mode has f1
    if not args.trajectory:
        env["MLIP_GPU_CHUNKS"] = "1"
    deck = args.out / (case + ".in")
    if args.nve_case:
        deck.write_text(nve_deck(case, args.precision, args.steps, args.timestep_fs, args.sample_every, args.skin))
    else:
        deck.write_text(carbon_deck(case, args.precision, args.steps, args.timestep_fs, args.skin, args.verify_end))
    files = [args.binary.resolve(), model, deck]
    other_deck = deck
    if args.candidate_skin is not None:
        other_deck = args.out / (case + ".alt.in")
        other_deck.write_text(carbon_deck(case, args.precision, args.steps, args.timestep_fs,
                                          args.candidate_skin, args.verify_end))
        files.append(other_deck)
    if data:
        files.append(data)
    if args.candidate:
        files.append(args.candidate.resolve())
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=(args.out / "gpu.csv").read_text(),
                cmd=sys.argv, seeds=seeds, modes=modes, repeats=args.repeats, steps=args.steps,
                precision=args.precision, case=case, atoms=n,
                sha256={str(k): digest(k) for k in files})
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for rep in range(1, args.repeats + 1):
        for mode, jobs, variant in (modes if rep % 2 else modes[::-1]):
            runenv = dict(env)
            fast = "f1" in mode.split(".")
            binary = args.candidate if fast else args.binary
            if fast:
                runenv["MLIP_GPU_INFER_FAST"] = "1"
                if args.device_list:
                    runenv["MLIP_GPU_DEVICE_LIST"] = "1"
            if variant:
                runenv["MLIP_GPU_VARIANT"] = variant
            folder = args.work / f"{mode}-{rep}"
            enabled, ranks = layout(mode, jobs, args.trajectory, args.ranks)
            with observe(meta["gpu"]) if args.telemetry else nullcontext() as stats:
                batch = run_batch(binary, other_deck if fast else deck, folder, seeds, jobs, enabled, runenv, ranks)
            if stats:
                batch["gpu"] = stats
            for row in batch["runs"]:
                worker = folder / str(row["seed"])
                text = (worker / "screen").read_text()
                loops = re.findall(rf"Loop time of ([\d.eE+-]+) on {ranks} procs for (\d+) steps with (\d+) atoms", text)
                if (len(loops) != 1 or list(map(int, loops[0][1:])) != [args.steps, n]
                        or "MD_COMPLETE" not in text or "Dangerous builds = 0" not in text
                        or "using auto" in text or ("mtpr_cuda: normalized powers" in text) != fast
                        or (fast and args.device_list and
                            text.count("mtpr_cuda: device neighbor list enabled") < ranks)):
                    raise ValueError(f"Bad cold run in {folder}")
                row["loop_s"] = float(loops[0][0])
                if args.nve_case:
                    row["energy"] = energy_trace(text, n, args.steps, args.timestep_fs, args.sample_every)
                if args.nve_case or args.verify_end:
                    row["end_check"] = check_end(worker, case, args.precision, env, args.binary.resolve())
            throughput = len(seeds) * args.steps / batch["wall_s"]
            with (args.out / "batches.jsonl").open("a") as out:
                print(json.dumps(dict(batch, mode=mode, rep=rep, steps=args.steps,
                                      variant=variant, sps=throughput)), file=out)
            print(f"BATCH {rep} {mode} {batch['wall_s']:.3f} s {throughput:.2f} steps/s")
    print("CAMPAIGN_COMPLETE")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()
