#!/usr/bin/env python3
"""Measure a fixed batch of independent one-rank fits on one allocated GPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile

from fit import derivative, digest, records, verify_linear


def batch_layout(text, budget, ordered=False):
    fixed = re.findall(r"^GPU training: fixed linear batch budget (\d+) MiB$", text, re.M)
    if set(fixed) != ({str(budget)} if budget else set()):
        raise ValueError("Unexpected linear batch budget")
    plans = set(re.findall(r"(\d+) site slots, (\d+) batch(?:es)?$", text, re.M))
    if ordered:
        # The regular derivative kernel does not allocate sparse site
        # slots or report its batch count. Check the requested budget.
        if plans:
            raise ValueError("Unexpected sparse plan in ordered training")
        return None, None
    if len(plans) != 1:
        raise ValueError("Missing or inconsistent linear batch plan")
    slots, batches = map(int, plans.pop())
    if min(slots, batches) < 1:
        raise ValueError("Invalid linear batch plan")
    return slots, batches


def verify_fit(text, configurations, ordered=False):
    verify_linear(text, False)
    method = derivative(text, "ordered" if ordered else "fast")
    if ("packed chain (ordered)" in text) != ordered:
        raise ValueError("Unexpected chain arithmetic")
    message = f"loss and gradient of {configurations} of {configurations} configurations on 1 GPU(s)"
    if ("training complete" not in text or message not in text or "packed chain" not in text
            or re.search(r"\bnan\b|\binf\b|training on the CPU|evaluated on the CPU|^ERROR\b",
                         text, re.I | re.M)):
        raise ValueError("Incomplete or unexpected GPU training")
    timing, = re.findall(r"BFGS loop timing: ([0-9.]+) s, (\d+) iterations, (\d+) evaluations", text)
    cached, = re.findall(r"BFGS reused (\d+) of (\d+) loss and gradient requests", text)
    loss = re.findall(r"BFGS iter (\d+): f=(\S+)", text)
    if (int(cached[0]) + int(timing[2]) != int(cached[1]) or
            text.count("GPU training: forward") != int(timing[2]) or
            [int(i) for i, _ in loss] != list(range(int(timing[1]))) or
            not all(math.isfinite(float(f)) for _, f in loss)):
        raise ValueError("Incomplete training trace")
    return dict(derivative=method, loop_s=float(timing[0]), iterations=int(timing[1]),
                evaluations=int(timing[2]), requests=int(cached[1]),
                trace=hashlib.sha256(json.dumps(loss).encode()).hexdigest())


def main():
    from replicas import run_workers, stop
    from telemetry import observe
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model", default="init")
    parser.add_argument("--trainset", default="sub96")
    parser.add_argument("--precision", choices=("fp64", "fp32", "fp32jac"), default="fp64")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--count", type=int, choices=(2, 4), default=4)
    parser.add_argument("--ordered", action="store_true", help="Use MLIP_GPU_TRAIN_FAST=ordered for all workers")
    parser.add_argument("--slae-mib", type=int, help="Fixed linear batch budget per client in MiB")
    args = parser.parse_args()
    if args.slae_mib is not None and not 1 <= args.slae_mib <= 8192:
        parser.error("--slae-mib must be between 1 and 8192")
    if min(args.iterations, args.repeats) < 1:
        parser.error("Use positive iteration and repeat counts")
    source = (args.inputs / (args.model + ".mtp")).resolve()
    data = (args.inputs / (args.trainset + ".cfg")).resolve()
    binary = args.binary.resolve()
    cases = sum(1 for _ in records(data))
    gpu = (args.out / "gpu.csv").read_text()
    modes = [("serial", 1, False), ("mps2", 2, True)]
    if args.count == 4:
        modes.append(("mps4", 4, True))
    modes.append(("plain" + str(args.count), args.count, False))
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=gpu.splitlines()[1].split(",")[1].strip(),
                model=args.model, configurations=cases, count=args.count, precision=args.precision,
                iterations=args.iterations, repeats=args.repeats, modes=modes, slae_mib=args.slae_mib,
                ordered=args.ordered,
                sha256={k.name: digest(k) for k in (source, data, binary)})
    (args.out / "ensemble.json").write_text(json.dumps(meta, indent=2) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_TRAIN_FAST="ordered" if args.ordered else "1",
               MLIP_TRAIN_TIMING="1", MLIP_GPU_TRAIN_TIMING="1")
    if args.precision == "fp32jac":
        env["MLIP_GPU_TRAIN_SLAE_FP32"] = "1"
    if args.slae_mib:
        env["MLIP_GPU_TRAIN_SLAE_MIB"] = str(args.slae_mib)

    def command(_):
        return [str(binary), "train", str(source), str(data), "--gpu=true",
                "--gpu_precision=" + args.precision[:4], "--iteration_limit=" + str(args.iterations),
                "--save_to=fitted.mtp"]

    ids = list(range(1, args.count + 1))
    print(meta)
    for rep in range(1, args.repeats + 1):
        for mode, jobs, mps in modes if rep % 2 else modes[::-1]:
            stem = f"{mode}-{rep}"
            metrics = {}
            with tempfile.TemporaryDirectory(prefix="mlip-training-", dir="/tmp") as tmp:
                work = Path(tmp) / stem

                def verify(folder, ranks):
                    log = args.out / f"{stem}-{folder.name}.log"
                    shutil.copyfile(folder / "screen", log)
                    text = log.read_text()
                    item = verify_fit(text, cases, args.ordered)
                    item["slots"], item["batches"] = batch_layout(text, args.slae_mib, args.ordered)
                    item.update(model=digest(folder / "fitted.mtp"), log=digest(log))
                    metrics[int(folder.name)] = item

                with observe(gpu) as stats:
                    batch = run_workers(command, work, ids, jobs, mps, env, 1, verify)
                if mps:
                    shutil.copyfile(work / "mps/server.log", args.out / f"{stem}.server")
                for row in batch["runs"]:
                    row.update(metrics[row["seed"]])
                batch.update(mode=mode, rep=rep, gpu=stats)
                with (args.out / "ensembles.jsonl").open("a") as out:
                    print(json.dumps(batch), file=out)
                print(f"BATCH {rep} {mode} {batch['wall_s']:.3f} s, "
                      f"{stats['max_used_MiB']:.0f} MiB, {stats['joules']:.0f} J")
    print("ENSEMBLE_COMPLETE")


if __name__ == "__main__":
    main()
