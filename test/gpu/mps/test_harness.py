"""Local checks for the campaign, summary and launcher. No CUDA runtime required."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import campaign as c
import cold
import frame
import stability
from replicas import assigned_cores, gpu_cpus, near_first, run_batch, task_cores
import summarize as s


class CampaignTests(unittest.TestCase):
    def test_nve_energy(self):
        for case in ("al500", "quartz24"):
            script = cold.nve_deck(case, "fp64", 90, 0.5, 40)
            for token in ("thermo 40\n", "timestep 0.0005", "create 600 ${seed}",
                          "fix integrate all nve", "run 90\n", "write_dump all custom forces.dump"):
                self.assertIn(token, script)
            self.assertNotIn("-cpu/", script)
            self.assertNotIn("../gate.sh", script)
        lines = [f"{i} 100 600 0 {10+i} 0 0 0 0 0 0" for i in (0, 40, 80, 90)]
        result = cold.energy_trace("\n".join(lines), 100, 90, 0.5, 40)
        self.assertAlmostEqual(result["slope_eV_atom_ps"], 20.0)
        self.assertAlmostEqual(result["range_eV_atom"], 0.9)
        self.assertAlmostEqual(result["duration_ps"], 0.045)
        for text in ("\n".join(lines[:-1]), "\n".join(lines).replace(" 600 ", " nan ")):
            with self.assertRaises(ValueError):
                cold.energy_trace(text, 100, 90, 0.5, 40)
        self.assertEqual(cold.layout("plain4.alt.f1", 4, None, 1), (False, 1))

    def test_single_trajectory_decks(self):
        for verify in (True, False):
            script = cold.carbon_deck("c26730", "fp32", 3120, 0.5, 1.25, verify)
            self.assertIn("3000 ${seed}", script)
            self.assertIn("neighbor 1.25 bin", script)
            self.assertIn("run 3120\n", script)
            self.assertIn("timestep 0.0005", script)
            self.assertEqual(script.count("\nrun "), 1)
            self.assertEqual(script.count("write_dump "), int(verify))
            self.assertEqual(script.count("MD_COMPLETE"), 1)
            self.assertNotIn("../gate.sh", script)

    def test_sanitizer_results(self):
        prefix = ("SLURM_JOB_ID = 101\nname, driver_version\nGPU, 560\n"
                  + "a"*64 + "  /private/build/lmp\n")
        passed = "Checking si24 fp64 with memcheck\nMD_COMPLETE\nERROR SUMMARY: 0 errors\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "san-101.out"
            for body in ("", passed * 2, passed.replace("0 errors", "1 error"),
                         passed.replace("MD_COMPLETE", "")):
                path.write_text(prefix + body + "SANITIZER_COMPLETE\n")
                with self.assertRaises(ValueError):
                    s.device_checks(path)
            path.write_text(prefix + passed + "SANITIZER_COMPLETE\n")
            job, results = s.device_checks(path)
            self.assertEqual(job, "101")
            self.assertNotIn("/private", json.dumps(results))
            self.assertEqual(results["sanitizer_passed"], ["si24 fp64 with memcheck"])

    def test_paired_cold_modes(self):
        test = [("ne1", 1, None), ("np8", 1, None), ("p8", 1, None)]
        modes = cold.paired(test)
        self.assertEqual(modes[::2], test)
        self.assertEqual([x[0] for x in modes[1::2]], [x[0] + ".alt.f1" for x in test])
        self.assertEqual([x[0] for x in cold.paired(test, True)[1::2]], [x[0] + ".alt.f1.d1" for x in test])
        for mode, jobs, _ in modes:
            self.assertEqual(cold.layout(mode, jobs, True, 8), s.decode(mode)[:2])
            self.assertEqual(s.build_name(["--candidate", "trial/build/lmp"], mode),
                             "trial" if ".alt." in mode else "baseline")
        for name, n, flag in [("plain8", 8, False), ("fixed4", 4, True), ("fixed1", 1, False)]:
            for mode, jobs, variant in cold.paired([(name, n, "shared8tf")]):
                self.assertEqual(cold.layout(mode, jobs, False, 8), (flag, 1))
                self.assertEqual(variant, "shared8tf")

    def test_modes(self):
        args = argparse.Namespace(binary="baseline", candidate="pipe12")
        with patch.object(c, "args", args, create=True):
            for mode in ("ne1", "ne8.c1", "p4.k15", "np2.vglobal8", "e16.i0.alt"):
                exe, mps, ranks, replicas, flags = c.options(mode)
                self.assertEqual((mps, ranks, replicas), s.decode(mode)[:3])
                self.assertEqual(exe, "pipe12" if mode.endswith(".alt") else "baseline")
            self.assertEqual(c.options("p4.k15")[4]["MLIP_MPS_SKIN"], "1.5")
            self.assertEqual(c.options("ne1.alt.f1")[4]["MLIP_GPU_INFER_FAST"], "1")
            self.assertEqual(c.options("p4.alt.f1.d1")[4]["MLIP_GPU_DEVICE_LIST"], "1")
            self.assertEqual(c.options("e8.a25.alt")[4]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "25")
            for bad in ("e0", "p3", "np8.v", "p2.alt.alt", "ne1.s2", "e4.c1.c4", "e1.k0",
                        "ne8.a10", "p2.a0", "e4.a101", "e2.a10.a20","ne1.f2","ne1.f1.f0"):
                with self.assertRaises(ValueError):
                    c.options(bad)

    def test_decks(self):
        for case in c.CASES:
            check, small = c.lammps(case, "fp64", 0, 0, cpu=True)
            run, full = c.lammps(case, "fp32", 100, 2, verify=True)
            self.assertLessEqual(small, full)
            self.assertIn("gpu=false precision=fp64", check)
            self.assertIn("run 0\n", check)
            self.assertIn("run 100 pre no", run)
            self.assertLess(run.index("shell sh ../done.sh"), run.index("write_dump"))
            self.assertIn("fx fy fz type", run)
        carbon, _ = c.lammps("c990", "fp32", 30, 2)
        self.assertIn("create 3000 20261114 ", carbon)
        for case in ("c7920", "c26730"):
            replica, n = c.lammps(case, "fp32", 100, 1)
            self.assertEqual(n, int(case[1:]))
            self.assertIn("replicate ", replica)
            self.assertIn("create 3000 20261113 ", replica)
            self.assertEqual(c.inputs(case, True)[2], 990)
        quartz, atoms = c.lammps("quartz26", "fp32", 1, 0)
        self.assertIn("quartz_relaxed_2x.data", quartz)
        self.assertEqual(atoms, 15552)
        self.assertIn("neighbor 1.5 bin", c.lammps("al64", "fp32", 10, 0, skin="1.5")[0])

    def test_timesteps(self):
        carbon, _ = c.lammps("c990", "fp32", 10, 0, timestep_fs=.25)
        self.assertIn("timestep 0.00025\n", carbon)
        for dt in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                c.lammps("c990", "fp32", 10, 0, timestep_fs=dt)
        for f in (1, 2, 4):
            script = stability.deck(20261123, "fp32", f, True, True)
            self.assertIn(f"timestep {0.001/f}\n", script)
            self.assertIn(f"run {1000*f}\n", script)
            self.assertIn(f"run {8760*f} pre no", script)
            self.assertIn(f"maxfiles 8 delay {9520*f}", script)
            self.assertIn("create 3000 20261123 ", script)
            self.assertIn("thermo 1\n", script)

    def test_wrapped_frame(self):
        reference = ([1., 2., 3.], [1., 2., 4.], [0.]*7)
        wrapped = ([9., -2., 15.], [2., 2., 4.], [0.]*7)
        bounds = [(0., 8.), (0., 4.), (0., 6.)]
        result = frame.compare(wrapped, reference, bounds)
        self.assertEqual(result["max_displacement"], 0.)
        self.assertEqual(result["max_force_error"], 1.)
        with self.assertRaises(ValueError):
            frame.compare(wrapped, reference)
        wrapped[0][1] += 1e-5
        with self.assertRaises(ValueError):
            frame.compare(wrapped, reference, bounds)
        with tempfile.TemporaryDirectory() as path:
            data = Path(path) / "dump"
            data.write_text("\n"*4 + "ITEM: BOX BOUNDS pp pp pp\n0 8\n0 4\n0 6\n")
            self.assertEqual(frame.periodic_box(data), bounds)
            data.write_text(data.read_text().replace("pp pp pp", "xy xz yz pp pp pp"))
            with self.assertRaises(ValueError):
                frame.periodic_box(data)

    def test_compare(self):
        ref = ([1., 2., 3.], [0.]*3, [0.]*7)
        self.assertEqual(c.compare("c990", "fp32", ref, ref)["max_errors"], [0.]*3)
        for i, err in enumerate((1e-4, 2e-4, 2.)):
            changed = [list(v) for v in ref]
            changed[i][-1] += err
            with self.assertRaises(ValueError):
                c.compare("c990", "fp32", changed, ref)
        with self.assertRaises(ValueError):
            list(s.accuracy("test", {("c990", "fp32", "static"): [
                dict(atoms=1, max_errors=[float("nan"), 0., 0.], limits=[1., 1., 1.])]}))

    def test_wave_requires_all_participants(self):
        # The second replica ends last. The wave lasts three seconds.
        row = dict(case="c990", precision="fp32", mode="e2", rep=1, mps=True,
                   ranks=1, replicas=2, pids=[11, 12], clients=[11, 12],
                   steps=90, wall_s=3., aggregate_sps=60., loop_sps=45.,
                   runs=[dict(start_ns=0, end_ns=2*10**9, seconds=2.),
                         dict(start_ns=10**9, end_ns=3*10**9, seconds=2.)])
        s.check_wave(row, 90, False)
        for corruption in (dict(wall_s=2.), dict(clients=[11]), dict(pids=[12, 12]),
                           dict(steps=45), dict(aggregate_sps=90.), dict(ranks=2)):
            with self.assertRaises(ValueError):
                s.check_wave(dict(row, **corruption), 90, False)
        with self.assertRaises(ValueError):
            s.check_wave(row, 90, True)

    def test_energy_window(self):
        state = dict(joules=44., watts=20., window_s=2.2, gpu_pct=32., max_used_MiB=400,
                     source="counter", samples=12)
        row = dict(gpu=state, mode="fixed4", rep=1, runs=[{}]*8, steps=100, wall_s=2.1)
        self.assertEqual(s.power_row(row, "job", "GPU")["steps"], 800)
        for error in (dict(watts=19.), dict(joules=float("inf")), dict(samples=0),
                      dict(gpu_pct=101.), dict(window_s=2.0, watts=22.)):
            with self.assertRaises(ValueError):
                s.power_row(dict(row, gpu=dict(state, **error)), "job", "GPU")


class LauncherTests(unittest.TestCase):
    def test_slurm_cpu_mapping(self):
        allowed = [96, 97, 98, 99, 114, 115, 116, 117, 118, 119]
        self.assertEqual(assigned_cores(allowed, 8, "192-197,228-237"),
                         [96, 97, 98, 114, 115, 116, 117, 118])
        self.assertEqual(assigned_cores(allowed, 3, "96,114-115"), [96, 114, 115])
        for ids in ("192-197,229-238", "96-102", "1-8"):
            with self.assertRaises(ValueError):
                assigned_cores(allowed, 8, ids)
        with patch("os.sched_getaffinity", return_value=set(allowed)), patch(
                "replicas.sp.check_output", return_value="  CPU_IDs=192-197,228-237 Mem=1"):
            with patch("replicas.gpu_cpus", return_value=None):
                cpus = task_cores(dict(SLURM_CPUS_PER_TASK="8", SLURM_JOB_ID="42"))
            self.assertEqual(cpus, [96, 97, 98, 114, 115, 116, 117, 118])
            with patch("replicas.gpu_cpus", return_value=set(range(112, 128))):
                cpus = task_cores(dict(SLURM_CPUS_PER_TASK="8", SLURM_JOB_ID="42"))
            self.assertEqual(cpus, [114, 115, 116, 117, 118, 96, 97, 98])

    def test_gpu_local_cores(self):
        self.assertEqual(near_first([17, 18, 66, 67], set(range(64, 128))), [66, 67, 17, 18])
        self.assertEqual(near_first([17, 18, 66, 67], None), [17, 18, 66, 67])
        device = self.work / "pci/0000:41:00.0"
        device.mkdir(parents=True)
        (device / "local_cpulist").write_text("64-127\n")
        smi = self.work / "nvidia-smi"
        smi.write_text(f"#!/bin/sh\ncat '{self.work / 'gpus.csv'}'\n")
        smi.chmod(0o700)
        uuid = "GPU-1a2b3c4d-0000-1111-2222-333344445555"
        one = f"{uuid}, 00000000:41:00.0\n"
        two = one + "GPU-99999999-0000-1111-2222-333344445555, 00000000:C1:00.0\n"
        with patch("replicas.PCI", self.work / "pci"):
            for rows, visible, near in ((one, "0", set(range(64, 128))),
                                        (one, "", set(range(64, 128))),
                                        (two, uuid[:12], set(range(64, 128))),
                                        (two, "0", None), (one, "GPU-ffff", None), (one, "1", None),
                                        (one.replace(":41:", ":42:"), "0", None)):
                (self.work / "gpus.csv").write_text(rows)
                self.assertEqual(gpu_cpus(dict(self.env, CUDA_VISIBLE_DEVICES=visible)), near, (rows, visible))
            smi.write_text("#!/bin/sh\nexit 9\n")
            self.assertIsNone(gpu_cpus(self.env))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out = self.work / "batch"
        self.deck = self.work / "in"
        self.deck.write_text("test")
        self.env = dict(os.environ, PATH=str(self.work)+os.pathsep+os.environ["PATH"],
                        CUDA_VISIBLE_DEVICES="0", SLURM_CPUS_PER_TASK="1")
        self.env.pop("SLURM_JOB_ID", None)
        self.worker = self.work / "worker"
        self.worker.write_text("""#!/bin/sh
echo "rank 0 -> node:GPU0/1"
echo "Loop time of 1 on 1 procs for 1 steps with 1 atoms"
echo "Status of client {PID: $$, UID: 123} is ACTIVE" >> "$CUDA_MPS_LOG_DIRECTORY/server.log"
""")
        self.worker.chmod(0o700)
        control = self.work / "nvidia-cuda-mps-control"
        control.write_text("""#!/bin/sh
if [ "$1" = "-d" ]; then
    echo "$CUDA_MPS_PIPE_DIRECTORY" > "$CUDA_MPS_LOG_DIRECTORY/start"
else
    read action
    echo "$action" > "$CUDA_MPS_LOG_DIRECTORY/stop"
fi
""")
        control.chmod(0o700)

    def launch(self, seeds=(15, 16)):
        return run_batch(self.worker, self.deck, self.out, seeds, 1, True, self.env)

    def test_batch_and_daemon_lifetime(self):
        result = self.launch()
        self.assertEqual(result, json.loads((self.out / "batch.json").read_text()))
        self.assertEqual([r["seed"] for r in result["runs"]], [15, 16])
        self.assertEqual((self.out / "mps/stop").read_text().strip(), "quit")
        self.assertFalse(Path((self.out / "mps/start").read_text().strip()).exists())
        with self.assertRaises(FileExistsError):
            self.launch()

    def test_cleanup_on_failure(self):
        self.worker.write_text("#!/bin/sh\nexit 3\n")
        with self.assertRaises(RuntimeError):
            self.launch()
        self.assertEqual((self.out / "mps/stop").read_text().strip(), "quit")
        self.assertFalse((self.out / "batch.json").exists())

    def test_missing_attachment(self):
        self.worker.write_text(self.worker.read_text().replace("PID: $$", "PID: 0"))
        with self.assertRaisesRegex(RuntimeError, "MPS client PIDs"):
            self.launch()

    def test_invalid_inputs(self):
        for invalid in ([], [5, 5], [0], [900000001]):
            with self.assertRaises(ValueError):
                self.launch(invalid)
        self.env["CUDA_VISIBLE_DEVICES"] = "0,1"
        with self.assertRaises(ValueError):
            self.launch()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
