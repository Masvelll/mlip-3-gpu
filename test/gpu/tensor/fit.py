#!/usr/bin/env python3
"""Alternate training implementations, measure complete mlp runs and recheck saved models."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_linear(text, cpu):
    """The CPU control must be explicit, and still run loss and gradient on the GPU."""
    if (("least squares: on the CPU" in text) != cpu or
            ("GPU training: least squares" in text) == cpu or
            "GPU training: forward" not in text):
        raise ValueError("Unexpected least-squares or gradient path")


def derivative(text, mode):
    """Audit the active linear solver. Auto may select MMA or sparse CUDA."""
    paths = [name for name, tag in (("mma", "Tensor Core derivatives"),
                                    ("sparse", "sparse CUDA derivatives"),
                                    ("control", "ordinary CUDA derivatives")) if tag in text]
    allowed = {"mma": ("mma",), "sparse": ("sparse",), "control": ("control",),
               "tensor": ("mma",), "fast": ("mma", "sparse"), "noreuse": ("mma", "sparse"),
               "peer": ("mma", "sparse"), "angular": ("sparse",), "linear": ("mma",)}
    if mode in ("angular", "linear"):
        if (("FP64 MMA moments" in text) != (mode == "angular") or
                ("traced moments" in text) != (mode == "linear")):
            raise ValueError(f"Unexpected {mode} moment path")
    if len(paths) > 1 or (paths or ["regular"])[0] not in allowed.get(mode, ("regular",)):
        raise ValueError(f"Unexpected {mode} derivative path {paths}")
    return paths[0] if paths else "regular"


def records(path):
    for body in re.findall(rb"BEGIN_CFG\s+.*?\s+END_CFG", path.read_bytes(), re.S):
        yield body+b"\n"


def holdout(train, database):
    def key(body):
        # Match the positions even if labels and metadata differ.
        cell = re.search(rb"SuperCell\s+(.*?)\s+AtomData", body, re.I | re.S)
        box = cell[1].split() if cell else []
        atoms = body.split(b"AtomData",1)[1].splitlines()[1:]
        n = int(body.split(b"Size",1)[1].split()[0])
        coords = [float(v) for line in atoms[:n] for v in line.split()[1:5]]
        if len(coords) != n*4 or len(box) not in (0,9):
            raise ValueError("Check AtomData format")
        return tuple(map(float, box))+tuple(coords)
    used = {key(r) for r in records(train)}
    chosen = []
    if not used:
        raise ValueError("Empty training set")
    for record in records(database):
        k = key(record)
        if k not in used:
            used.add(k)
            chosen.append(record)
            if len(chosen)==16:
                return b"\n".join(chosen)
    raise ValueError("Need 16 configurations outside the benchmark subset")


def compare_predictions(predicted, reference):
    changes = {key: [] for key in ("E", "F", "S")}
    if len(predicted) != len(reference):
        raise ValueError("Missing validation predictions")
    for now, old in zip(predicted, reference):
        a, b = now.split(), old.split()
        if a[0] != b[0]:
            raise ValueError("Validation prediction order mismatch")
        delta = abs(float(a[1])-float(b[1]))
        if not math.isfinite(delta):
            raise ValueError("Nonfinite validation prediction")
        changes[a[0]].append(delta)
    if len(changes["E"]) != 16 or len(changes["S"]) != 16*9 or not changes["F"]:
        raise ValueError("Incomplete validation set")
    return {key: dict(count=len(seq), maximum=max(seq),
                      rms=math.sqrt(math.fsum(x*x for x in seq)/len(seq)))
            for key, seq in changes.items()}


def run(scratch):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Optional separate baseline executable")
    p.add_argument("--reference-cpu-linear", action="store_true",
                   help="Require CPU least squares only for base on a GPU with limited shared memory")
    p.add_argument("--control", type=Path, help="Matched scalar CUDA executable for the control mode")
    p.add_argument("--peer", type=Path, help="Second fast executable to compare within the same allocation")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="init")
    p.add_argument("--trainset", default="sub96")
    p.add_argument("--subset", type=int, help="Use the first N configurations of --trainset")
    p.add_argument("--predict", type=Path, help="CPU prediction driver (defaults to sibling of mlp)")
    p.add_argument("--precision", choices=("fp64","fp32","fp32jac"), default="fp64")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--fp64-from", type=int, default=-1)
    p.add_argument("--check-every", type=int, default=0)
    p.add_argument("--modes", default="base,default,bfgs,tensor,fast")
    args = p.parse_args()
    modes = args.modes.split(",")
    if min(args.ranks,args.iterations,args.repeats) < 1:
        p.error("Use positive ranks, iterations and repeats")
    if modes[0] != "base" or len(modes) != len(set(modes)) or not set(modes) <= {
            "base", "global", "default", "reuse", "ordered", "bfgs", "plain", "tensor", "noreuse",
            "control", "mma", "sparse", "fast", "peer", "angular", "linear"}:
        p.error("Start with base, then select distinct modes from global,default,reuse,ordered,bfgs,plain,tensor,noreuse,control,mma,sparse,fast,peer,angular,linear")
    if {"angular", "linear"}.intersection(modes) and args.precision != "fp64":
        p.error("Use an FP64 fit on sm_80 with the factors test binary")
    if "peer" in modes and args.peer is None:
        p.error("Supply --peer for the second fast executable")
    if "control" in modes and args.control is None:
        p.error("Supply --control for the ordinary CUDA comparison")
    args.binary = args.binary.resolve()
    args.inputs = args.inputs.resolve()
    predict = args.predict.resolve() if args.predict else args.binary.with_name("predict")
    source = args.inputs/(args.model+".mtp")
    train = args.inputs/(args.trainset+".cfg")
    if args.subset is not None:
        rows = list(records(train))
        if not 1 <= args.subset <= len(rows):
            p.error("Subset is empty or larger than the input")
        train = scratch/f"sub{args.subset}.cfg"
        train.write_bytes(b"\n".join(rows[:args.subset]))
    test = holdout(train, args.inputs/"train_short.cfg")
    reference = args.reference.resolve() if args.reference else args.binary
    names = [args.binary, source, train, predict]
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=(args.out/"gpu.csv").read_text().splitlines()[1].split(",")[0],
                precision=args.precision, ranks=args.ranks, modes=modes, iterations=args.iterations,
                configurations=sum(1 for _ in records(train)), trainset=args.trainset,
                fp64_from=args.fp64_from, check_every=args.check_every, reference_cpu_linear=args.reference_cpu_linear,
                repeats=args.repeats, sha256={p.name:digest(p) for p in names})
    meta["sha256"]["validation.cfg"] = hashlib.sha256(test).hexdigest()
    meta["sha256"]["reference"] = digest(reference)
    if args.control:
        meta["sha256"]["control"] = digest(args.control)
    if args.peer:
        meta["sha256"]["peer"] = digest(args.peer)
    (args.out/"fit.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta,flush=True)
    baseline = None
    expected = {}
    for rep in range(1,args.repeats+1):
        for mode in modes if rep%2 else modes[::-1]:
            env = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
            # Ordered is the default of mlp train. Modes that do not name a
            # setting are the original sweeps.
            env.update(MLIP_GPU_TRAIN_TIMING="1", MLIP_TRAIN_TIMING="1", MLIP_GPU_TRAIN_FAST="0")
            if mode == "global":
                env["MLIP_GPU_TRAIN_WS"] = "global"
            if mode in ("fast", "peer", "noreuse", "bfgs", "plain", "control", "sparse", "mma", "angular", "linear"):
                env["MLIP_GPU_TRAIN_FAST"] = "1"
            if mode == "ordered":
                env["MLIP_GPU_TRAIN_FAST"] = "ordered"
            if mode in ("noreuse", "bfgs", "reuse"):
                env["MLIP_GPU_TRAIN_REUSE"] = "1" if mode == "reuse" else "0"
            if args.fp64_from >= 0:
                env["MLIP_GPU_TRAIN_FP64_FROM"] = str(args.fp64_from)
            if args.check_every > 0:
                env["MLIP_GPU_TRAIN_PREC_CHECK"] = str(args.check_every)
            if mode in ("tensor", "bfgs", "plain"):
                env["MLIP_GPU_TRAIN_TENSOR"] = "1" if mode == "tensor" else "0"
            if mode in ("mma", "sparse", "control", "angular", "linear"):
                env["MLIP_GPU_TRAIN_TENSOR"] = "cuda" if mode in ("sparse", "angular") else "1"
            if mode in ("angular", "linear"):
                env["MLIP_BENCH_ANGULAR_MMA"] = "1" if mode == "angular" else "0"
            if args.precision=="fp32jac":
                env["MLIP_GPU_TRAIN_SLAE_FP32"]="1"
            with tempfile.TemporaryDirectory(prefix="mlip-fit-",dir="/tmp") as tmp:
                wd=Path(tmp)
                shutil.copyfile(source,wd/"initial.mtp")
                (wd/"validation.cfg").write_bytes(test)
                exe=reference if mode in ("base", "global") else args.binary
                if mode=="control":
                    exe=args.control.resolve()
                if mode=="peer":
                    exe=args.peer.resolve()
                launch=["mpiexec","-bootstrap","fork","-n",str(args.ranks),str(exe)]
                cmd=launch+["train","initial.mtp",str(train),"--gpu=true",
                            "--gpu_precision="+args.precision[:4], "--iteration_limit="+str(args.iterations),
                            "--save_to=fitted.mtp"]
                log=args.out/f"{mode}-{rep}.log"
                with log.open("wb") as stream:
                    t=time.monotonic()
                    sp.run(cmd,check=True,env=env,cwd=wd,stdout=stream,stderr=sp.STDOUT,timeout=1200)
                    seconds=time.monotonic()-t
                text=log.read_text()
                verify_linear(text, args.reference_cpu_linear and mode == "base")
                derivative(text, mode)
                if re.search(r"evaluated on the CPU|training on the CPU|no CUDA device|GPU training on .*?(failed|not possible)|\bnan\b|\binf\b",text,re.I):
                    raise RuntimeError(f"Unverified fit {log}")
                if ("BFGS loop timing:" not in text or
                        (mode == "global" and "forward: global workspace" not in text) or
                        ("packed chain (ordered)" in text) != (mode == "ordered") or
                        ("packed chain" in text) != (mode in ("ordered", "fast", "peer", "noreuse", "bfgs", "plain", "control", "sparse", "mma", "angular", "linear")) or
                        ("BFGS reused" in text) != (mode in ("ordered", "fast", "peer", "reuse", "control", "plain", "sparse", "mma", "angular", "linear") and args.check_every <= 0)):
                    raise RuntimeError(f"Missing timing or GPU path in {log}")
                # Identical arithmetic (including reuse) must give identical models.
                group = {"default":"base", "reuse":"base", "ordered":"base", "noreuse":"fast", "plain":"bfgs"}.get(mode, mode)
                model = digest(wd/"fitted.mtp")
                if expected.setdefault(group, model) != model:
                    raise ValueError(f"Different fitted model within {group} in {log}")
                val=args.out/f"{mode}-{rep}.check"
                with val.open("wb") as stream:
                    sp.run(launch+["check_errors","fitted.mtp","validation.cfg"], env=env, cwd=wd,
                           check=True,stdout=stream,stderr=sp.STDOUT,timeout=300)
                if len(re.findall(r"RMS +absolute difference = [-+eE0-9.]+", val.read_text())) != 5:
                    raise ValueError("Incomplete check_errors output")
                sp.run([str(predict), "fitted.mtp", "validation.cfg", "cpu.txt"],
                       env=env, cwd=wd, check=True, timeout=300)
                prediction = (wd/"cpu.txt").read_text().splitlines()
                if baseline is None:
                    baseline = prediction
                changes = compare_predictions(prediction, baseline)
                row = dict(mode=mode, rep=rep, wall_s=seconds, model=model,
                           log=digest(log), validation=digest(val), vs_first_base=changes)
                print("FIT",row,flush=True)
                with (args.out/"fits.jsonl").open("a") as out:
                    print(json.dumps(row),file=out)
    print("FIT_COMPLETE")


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="mlip-subset-", dir="/tmp") as directory:
        run(Path(directory))
