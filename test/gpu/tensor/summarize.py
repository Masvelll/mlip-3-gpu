#!/usr/bin/env python3
"""Check raw training benchmark evidence and export timings without model or user data."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from fit import derivative
from ensemble import batch_layout, verify_fit

NUMBER = r"[-+.0-9eE]+"
TIMING = re.compile(
    r"BFGS loop timing: ([0-9.]+) s, (\d+) iterations, (\d+) evaluations: "
    r"loss and gradient ([0-9.]+) s, reduction ([0-9.]+) s, BFGS update ([0-9.]+) s, "
    r"saving the potential ([0-9.]+) s, least squares ([0-9.]+) s, other ([-0-9.]+) s")
SHA = re.compile(r"^([a-f0-9]{64})  (.+)$", re.M)


def check(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1024)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_name(log):
    return re.search(r"^NVIDIA [^,\n]+,", log, re.M)[0][:-1]


def finite(x):
    x = float(x)
    check(math.isfinite(x), "nonfinite result")
    return x


def positive(x):
    x = finite(x)
    check(x > 0, "missing or nonpositive time")
    return x


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def angular(log):
    """Keep the per-step moment algorithm separate from the linear solve."""
    paths = []
    if "FP64 MMA moments" in log:
        paths.append("fp64_mma")
    if "compensated MMA moments" in log:
        paths.append("tf32_mma")
    if "traced moments" in log:
        paths.append("trace")
    return "+".join(paths) if paths else "direct"


def training_errors(log):
    errors = re.findall(r"(?:Maximal|Average|RMS) +absolute difference = (\S+)", log)
    check(len(errors) == 15, "incomplete training report")
    return [finite(value) for value in errors]


def fit_metrics(log, validation):
    matches = TIMING.findall(log)
    check(len(matches) == 1 and "training complete" in log, "incomplete training")
    times = list(map(finite, matches[0]))
    loop, iterations, evaluations, loss, reduction, update, save, least, other = times
    check(abs(sum(times[3:])-loop) < 0.05, "loop timer discrepancy")
    iters = re.findall(r"BFGS iter (\d+): f=("+NUMBER+r")", log)
    check([int(i) for i, _ in iters] == list(range(int(iterations))), "incomplete loss trace")
    check(all(math.isfinite(float(x)) for _, x in iters), "nonfinite training objective")
    cached = re.findall(r"BFGS reused (\d+) of (\d+) loss and gradient requests", log)
    reused, requests = map(int, cached[0]) if cached else (0, int(evaluations))
    check(len(cached) == log.count("BFGS reused") <= 1 and requests == evaluations+reused,
          "inconsistent reuse count")
    checks = log.count("precision check at BFGS iteration ")
    check(log.count("GPU training: forward") == evaluations + checks, "missing GPU evaluations")
    rms = list(map(finite, re.findall(r"RMS +absolute difference = ("+NUMBER+r")", validation)))
    check(len(rms) == 5, "incomplete validation")
    reason = re.findall(r"BFGS ended due to (.+)|^(step limit reached)$", log, re.M)
    check(len(reason) == 1, "missing termination reason")
    return dict(iterations=int(iterations), requests=requests, evaluations=int(evaluations),
                reused=reused, checks=checks, loop_s=loop, loss_grad_s=loss, reduce_s=reduction,
                update_s=update, save_s=save, linear_s=least, other_s=other,
                stop="".join(reason[0]), last_loss=finite(iters[-1][1]),
                trace_sha256=hashlib.sha256(json.dumps(iters).encode()).hexdigest(),
                validation_E_RMS=rms[1], validation_F_RMS=rms[2], validation_S_RMS=rms[4])


def fits(folder, job, out, meta):
    check("FIT_COMPLETE" in out, job)
    info = json.loads((folder/"fit.json").read_text())
    check(str(info["job"]) == job, job)
    meta.update(info)
    meta["driver_sha256"] = sha(folder/"fit.py")
    rows, seen = [], set()
    exact = {}
    for line in (folder/"fits.jsonl").read_text().splitlines():
        r = json.loads(line)
        mode, rep = r["mode"], r["rep"]
        stem = folder/f"{mode}-{rep}"
        check((mode, rep) not in seen, stem)
        seen.add((mode, rep))
        log, val = stem.with_suffix(".log"), stem.with_suffix(".check")
        check(sha(log) == r["log"] and sha(val) == r["validation"], stem)
        raw = log.read_text()
        metrics = fit_metrics(raw, val.read_text())
        method = derivative(raw, mode)
        packed = "packed chain" in raw
        check(("packed chain (ordered)" in raw) == (mode == "ordered"), stem)
        check(packed == (mode in ("ordered", "fast", "peer", "noreuse", "control", "bfgs", "plain", "mma", "sparse", "angular", "linear")), stem)
        cpu = mode == "base" and info.get("reference_cpu_linear", False)
        check(("least squares: on the CPU" in raw) == cpu and
              ("GPU training: least squares" in raw) != cpu, stem)
        if mode == "global":
            check("forward: global workspace" in raw, stem)
        check(metrics["iterations"] <= info["iterations"], stem)
        group = {"ordered": "base", "reuse": "base", "default": "base", "noreuse": "fast", "plain": "bfgs"}.get(mode, mode)
        report = training_errors(raw)
        result = (r["model"], metrics["trace_sha256"], metrics["requests"], report)
        check(exact.setdefault(group, result) == result, f"fit differs within {group} in {stem}")
        n = int(re.search(r"(\d+) configurations found in the training set", raw)[1])
        precision = info["precision"]
        row = dict(job=job, gpu=info["gpu"], configurations=n, precision=precision, cpu_linear=cpu,
                   derivative="cpu" if cpu else method, angular=angular(raw),
                   train_E_RMS=report[5], train_F_RMS=report[8], train_S_RMS=report[14],
                   ranks=info["ranks"], mode=mode, rep=rep, wall_s=positive(r["wall_s"]), **metrics)
        for tag in "EFS":
            delta = r["vs_first_base"][tag]
            check(delta["count"] > 0 and 0 <= finite(delta["rms"]) <= finite(delta["maximum"]), stem)
            row.update({tag+"_count": delta["count"], tag+"_max": delta["maximum"], tag+"_rms": delta["rms"]})
            if group == "base":
                check(delta["maximum"] == 0, stem)
        row.update(model_sha256=r["model"], log_sha256=r["log"], check_sha256=r["validation"])
        rows.append(row)
    check(seen == {(m, i+1) for m in info["modes"] for i in range(info["repeats"])}, job)
    return rows


@lru_cache(maxsize=256)
def matrix_errors(path, reference, n):
    import numpy as np
    a, b = [np.fromfile(str(p), dtype="<f8") for p in (path, reference)]
    check(a.size == b.size == n*(n+1), path)
    def relative(x, y):
        check(np.all(np.isfinite(x)) and np.all(np.isfinite(y)), path)
        denom = float(np.max(np.abs(y)))
        diff = float(np.max(np.abs(x-y)))
        return diff/denom if denom else diff
    upper = np.triu_indices(n)
    return (relative(a[:-n].reshape(n,n)[upper], b[:-n].reshape(n,n)[upper]),
            relative(a[-n:], b[-n:]))


def kernels(folder, job, out, meta):
    check("TRAIN_BENCH_COMPLETE" in out, job)
    meta["gpu"] = gpu_name(out)
    meta["inputs"] = {}
    meta["executables"] = []
    for digest, name in SHA.findall(out):
        base = Path(name).name
        if base in {"slae", "grad"}:
            meta["executables"].append([base, digest])
        elif base.endswith((".mtp", ".cfg")):
            check(meta["inputs"].setdefault(base, digest) == digest, job)
    rows, seen = [], set()
    for block in out.split("GRADTEST ")[1:]:
        desc, rest = block.split("\n", 1)
        data, pot, prec, mode, rep = desc.split()
        grad, jac = rest.split("JACTEST "+desc+"\n")
        key = (data, pot, prec, mode, int(rep))
        check(prec in ("fp64", "fp32", "mixed"), key)
        if mode == "base" and "forward: global workspace" in jac:
            meta["reference_global_linear"] = True
        check(key not in seen, key)
        seen.add(key)
        check("repeated evaluations bit-identical: yes" in grad, key)
        check("repeated assembly bit-identical: yes" in jac, key)
        method = derivative(jac, mode)
        check(("packed chain (ordered)" in grad) == (mode == "ordered"), key)
        check(("packed chain" in grad) == (mode in ("ordered", "fast", "control", "bfgs", "mma", "sparse")), key)
        configs, atoms, terms, n = map(int, re.search(
            r"(\d+) configurations, (\d+) atoms, (\d+) rows, (\d+) unknowns", jac).groups())
        forward, backward, iters = re.search(
            r"GPU: forward ([\d.]+) ms .*?gradient ([\d.]+) ms .*?\((\d+) reps", grad).groups()
        linear, assemblies = re.search(r"GPU ([\d.]+) s = .*?\((\d+) reps\)", jac).groups()
        dump = folder/f"{data}-{pot}-{prec}-{mode}-1.bin"
        reference = folder/f"{data}-{pot}-{prec}-base-1.bin"
        if not reference.exists():
            reference = folder/f"{data}-{pot}-{prec}-default-1.bin"
        printed = re.search(r"^([0-9a-f]{64})  "+re.escape(desc.replace(" ","-"))+r"\.bin$", jac, re.M)
        check(printed and printed[1] == sha(dump), key)
        if mode in ("default", "ordered"):
            check(sha(reference) == printed[1], key)
        dm, dv = matrix_errors(dump, reference, n)
        linear_tol = 1e-11 if prec in ("fp64", "mixed") else 1e-4
        check(max(dm, dv) <= linear_tol, key)
        row = dict(job=job, gpu=meta["gpu"], dataset=data, configurations=configs, atoms=atoms,
                   model=pot, rows=terms, unknowns=n, precision=prec, mode=mode, rep=rep, derivative=method,
                   angular=angular(grad),
                   calls=int(iters), forward_ms=positive(forward), gradient_ms=positive(backward),
                   assemblies=int(assemblies), linear_ms=round(positive(linear)*1000, 3),
                   vs_base_matrix=dm, vs_base_rhs=dv, sha256=printed[1])
        fields = ("grad", "energy", "force", "stress", "matrix", "rhs", "solution", "residual")
        values = [""]*len(fields)
        if data == "sub4":
            check("PASS (tolerance" in grad and "PASS (tolerance" in jac, key)
            g = re.search(r"gradient: max .*? = ("+NUMBER+")", grad)[1]
            efs = re.search(r"forward: energy (\S+), forces (\S+), stresses (\S+) ", grad).groups()
            m = re.search(r"matrix: max .*? = (\S+), .*?vector: (\S+)", jac).groups()
            sol = re.search(r"solutions: max .*? = (\S+); .*?relative increase (\S+)", jac).groups()
            values = list(map(finite, [g, *efs, *m, *sol]))
            check(values[0] <= (1e-11 if prec == "fp64" else 1e-4), key)
            check(max(values[4:6]) <= linear_tol, key)
        row.update({"cpu_"+name: x for name, x in zip(fields, values)})
        rows.append(row)
    check(rows and len(seen) == out.count("JACTEST "), job)
    return rows


def summary(rows, keys, fields):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        check(sorted(int(r["rep"]) for r in group) == list(range(1, len(group)+1)), key)
        result = dict(zip(keys, key))
        result["repeats"] = len(group)
        for f in fields:
            result[f] = float(format(statistics.median(r[f] for r in group), ".10g"))
        yield result


def build_info(out, meta):
    check("TRAIN_BUILD_COMPLETE" in out, "unfinished build")
    names = {path:digest for digest, path in SHA.findall(out)
             if not Path(path).is_absolute() and ".." not in Path(path).parts}
    check({"bin/grad", "bin/slae", "bin/mlp"}.issubset(names), "missing binaries")
    meta["sha256"] = names
    meta["instructions"] = re.findall(r"^MMA sm_\d+ .+$", out, re.M)


def check_run(out, meta):
    check("TRAIN_CHECK_COMPLETE" in out, "incomplete regression or sanitizer run")
    meta["gpu"] = gpu_name(out)
    meta["regressions"] = out.count("GPU training regression tests PASS")
    meta["sanitizer"] = len(re.findall(r"^Sanitizer ", out, re.M))
    check(meta["sanitizer"] == out.count("ERROR SUMMARY: 0 errors") +
          out.count("RACECHECK SUMMARY: 0 hazards"), "sanitizer failure")
    check(meta["regressions"] or meta["sanitizer"], "missing checks")
    meta["sha256"] = {Path(name).name: digest for digest, name in SHA.findall(out)}


def gram_rows(job, out, meta):
    check("TRAIN_SCREEN_COMPLETE" in out, job)
    meta["gpu"] = gpu_name(out)
    files = {name: digest for digest, name in SHA.findall(out) if name.endswith(".bin")}
    timings = []
    for data in out.split("\nSLAE ")[1:]:
        desc, text = data.split("\n", 1)
        model, precision, mode = desc.split()
        name = f"{model}-{precision}"
        check(files[name+"-ordinary.bin"] == files[name+"-tensor.bin"], desc)
        samples = re.findall(r"^STAGES ms rows (\S+) gram (\S+) reduce (\S+) rhs (\S+) batches (\d+)$",
                             text, re.M)
        elapsed, reps = re.search(r"^GPU (\S+) s = .*?\((\d+) reps\)", text, re.M).groups()
        check("repeated assembly bit-identical: yes" in text and len(samples) == int(reps)+1, desc)
        rows, gram, reduction, rhs, batches = [statistics.median(map(finite, col))
                                                for col in zip(*samples[1:])]
        timings.append(dict(job=job, gpu=meta["gpu"], model=model, precision=precision,
                            mode=mode, repeats=reps, batches=int(batches), rows_ms=rows, gram_ms=gram,
                            reduction_ms=reduction, rhs_ms=rhs, total_ms=positive(elapsed)*1000,
                            sha256=files[name+"-ordinary.bin"]))
    check(timings and len(timings) == len(files), job)
    return timings


def ensemble_rows(folder, job, out, meta):
    check("ENSEMBLE_COMPLETE" in out, job)
    info = json.loads((folder/"ensemble.json").read_text())
    check(info["job"] == job, job)
    meta.update(info)
    meta["sha256"]["ensembles.jsonl"] = sha(folder/"ensembles.jsonl")
    meta["sources"] = {p.name: sha(p) for p in folder.iterdir() if p.suffix in (".sbatch", ".py")}
    reference = None
    seen = set()
    result = []
    count = info["count"]
    for line in (folder/"ensembles.jsonl").read_text().splitlines():
        batch = json.loads(line)
        name, rep = batch["mode"], batch["rep"]
        stem = f"{name}-{rep}"
        check([name, batch["jobs"], batch["mps"]] in info["modes"], stem)
        check((name, rep) not in seen and batch["ranks"] == 1, stem)
        seen.add((name, rep))
        runs = batch["runs"]
        check([r["seed"] for r in runs] == list(range(1, count+1)), stem)
        pids = {r["pid"] for r in runs}
        check(len(pids) == count and len({r["cpu"] for r in runs}) == batch["jobs"], stem)
        if batch["mps"]:
            server = folder/f"{stem}.server"
            attached = {int(x) for x in re.findall(r"Status of client \{PID: (\d+), [^}]*\} is ACTIVE",
                                                   server.read_text())}
            check(pids == attached, stem)
            meta["sha256"][server.name] = sha(server)
        wall = positive(batch["wall_s"])
        gpu = batch["gpu"]
        check(wall <= gpu["window_s"] < wall+5 and 0 <= gpu["gpu_pct"] <= 100, stem)
        for r in runs:
            log = folder / f"{stem}-{r['seed']}.log"
            check(sha(log) == r["log"] and re.fullmatch(r"[a-f0-9]{64}", r["model"]), stem)
            text = log.read_text()
            ordered = info.get("ordered", False)
            metrics = verify_fit(text, info["configurations"], ordered)
            budget = info.get("slae_mib")
            slots, batches = batch_layout(text, budget, ordered)
            if "slae_mib" in info:
                check((r["slots"], r["batches"]) == (slots, batches), stem)
            check(all(r[k] == v for k, v in metrics.items()), stem)
            duration = r["end_s"]-r["start_s"]
            check(0 <= r["start_s"] < r["end_s"] <= wall and 0 < r["loop_s"] <= duration, stem)
            if reference is None:
                check(name == "serial" and rep == 1, job)
                reference = r
            if budget:
                check(all(r[k] == reference[k] for k in ("model", "trace", "slots", "batches")),
                      f"{job} {stem} run {r['seed']} disagrees with fixed-budget reference")
            result.append(dict(job=job, gpu=info["gpu"], configurations=info["configurations"],
                               model=info["model"], precision=info["precision"], ordered=int(ordered), mode=name,
                               clients=batch["jobs"], mps=int(batch["mps"]), rep=rep, run=r["seed"],
                               count=count, batch_wall_s=wall, run_s=duration, **metrics,
                               slae_mib=budget, slots=slots, batches=batches,
                               model_sha256=r["model"], log_sha256=r["log"],
                               same_model=int(r["model"] == reference["model"]),
                               same_trace=int(r["trace"] == reference["trace"]),
                               batch_joules=positive(gpu["joules"]), energy_source=gpu["source"],
                               batch_gpu_pct=gpu["gpu_pct"], batch_MiB=positive(gpu["max_used_MiB"])))
    check(seen == {(m[0], i+1) for m in info["modes"] for i in range(info["repeats"])}, job)
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--raw", type=Path, nargs="+", required=True, help="Sites with logs and fit/JOB folders")
    parser.add_argument("--fits", nargs="+", default=[])
    parser.add_argument("--kernels", nargs="+", default=[])
    parser.add_argument("--builds", nargs="+", default=[])
    parser.add_argument("--checks", nargs="+", default=[])
    parser.add_argument("--gram", nargs="+", default=[])
    parser.add_argument("--ensembles", nargs="+", default=[])
    args = parser.parse_args()
    manifest, runs, bench, gram, workers = {}, [], [], [], []
    for kind in ("builds", "checks", "fits", "kernels", "gram", "ensembles"):
        for job in getattr(args, kind):
            check(job.isdigit() and job not in manifest, job)
            files = [p for d in args.raw for p in d.glob(f"*-{job}.out")]
            check(len(files) == 1, job)
            raw = files[0]
            m = manifest[job] = dict(kind=kind, stdout_sha256=sha(raw))
            out = raw.read_text()
            folder = raw.parent/"fit"/job
            if kind == "fits":
                runs.extend(fits(folder, job, out, m))
            elif kind == "kernels":
                bench.extend(kernels(folder, job, out, m))
            elif kind == "builds":
                build_info(out, m)
            elif kind == "gram":
                gram.extend(gram_rows(job, out, m))
            elif kind == "ensembles":
                workers.extend(ensemble_rows(folder, job, out, m))
            else:
                check_run(out, m)
    check(manifest, "select benchmark jobs")
    args.dest.mkdir(exist_ok=True, parents=True)
    write_csv(args.dest/"fits.csv", runs)
    write_csv(args.dest/"ensembles.csv", workers)
    write_csv(args.dest/"gram.csv", gram)
    write_csv(args.dest/"kernels.csv", bench)
    write_csv(args.dest/"fit_medians.csv", list(summary(
        runs, ("job", "gpu", "configurations", "precision", "ranks", "mode", "cpu_linear", "derivative", "angular"),
        ("wall_s", "iterations", "requests", "evaluations", "loop_s", "loss_grad_s",
         "save_s", "linear_s", "validation_E_RMS", "validation_F_RMS", "validation_S_RMS"))))
    write_csv(args.dest/"kernel_medians.csv", list(summary(
        bench, ("job", "gpu", "dataset", "model", "precision", "mode", "derivative", "angular"),
        ("forward_ms", "gradient_ms", "linear_ms"))))
    (args.dest/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(f"Checked {len(manifest)} jobs, {len(runs)} complete fits, "
          f"{len(workers)} batch workers, {len(bench)} gradient and assembly tests")


if __name__ == "__main__":
    run()
